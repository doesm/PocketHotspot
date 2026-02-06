"""
Factory for creating atom selection method instances.

This module provides a factory pattern for creating instances of different
atom selection methods (score-based, pharmacophore locator, H-bond predictor, random).
"""

import logging
from typing import Dict, Any

from .base_method import BaseAtomSelectionMethod
from .hbond_predictor import HbondPredictorMethod
from .pharmacophore_locator import PharmacophoreLocatorMethod
from .random import RandomAtomSelectorMethod
from .score_based import AffinityBasedMethod

logger = logging.getLogger('sample')


class MethodFactory:
    """Factory for creating atom selection methods."""
    
    _method_classes: Dict[str, type] = {
        'score_based': AffinityBasedMethod,
        'pharmacophore_locator': PharmacophoreLocatorMethod,
        'hbond_predictor': HbondPredictorMethod,
        'random': RandomAtomSelectorMethod,
    }
    
    @classmethod
    def create_method(cls, method_name: str, **kwargs) -> BaseAtomSelectionMethod:
        """
        Creates an instance of the specified method.
        
        Args:
            method_name: Name of the method to create
            **kwargs: Parameters for the method constructor
            
        Returns:
            Instance of the method
            
        Raises:
            ValueError: If method_name is not recognized
        """
        if method_name not in cls._method_classes:
            available = ', '.join(cls._method_classes.keys())
            raise ValueError(f"Unknown method: {method_name}. Available methods: {available}")
        
        method_class = cls._method_classes[method_name]
        return method_class(**kwargs)
    
    @classmethod
    def list_methods(cls):
        """Lists all available methods and their descriptions."""
        print("Available atom selection methods:")
        print("-" * 60)
        for name, method_class in cls._method_classes.items():
            # Create a temporary instance to get description
            try:
                instance = method_class()
                desc = instance.get_method_description()
            except Exception:
                desc = "Description not available"
            print(f"  {name:25s} - {desc}")
        print("-" * 60)
    


